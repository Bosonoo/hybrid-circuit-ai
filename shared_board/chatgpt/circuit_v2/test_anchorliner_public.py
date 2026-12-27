"""ANCHORLINER. Grade a series of answers with travel and check old contributions."""
from pathlib import Path
from collections import defaultdict
import functools,sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_anchorline_public as b
import test_farecheck_public as d
from test_anchorline_public import u,c,table,TYPES,N,CASES,STEPS,practice
FAMILIES=u.p.FAMILIES
ARMS=("side","through")
SCHEDULES={"quiet":(32,),"one":(4,32),"four":(4,8,16,24,32)}
RECORDS=("fits","old","answers","challenge")
MEASURES=("original","scores","results","paired","choices")


@functools.lru_cache(None)
def histories():
    known = {t[1] for part in b.s.histories() for t in part}
    for deck in ("original","fresh"): known.update(zip(*d.routes(deck)[1][1:]))
    assert len(known)==368
    rand=random.Random(9451013)
    to={(a,y):j for panel in c.deck() for a,j,y in panel}
    goal={(a,j):y for panel in c.deck() for a,j,y in panel}
    starts=list(range(N))*(CASES//N)
    commands=[[] for _ in range(32)]
    for finish in range(N):
        for _ in range(4):
            orders=tuple(rand.randrange(N) for _ in range(31))
            assert orders not in known
            known.add(orders)
            commands[0].extend(to[a,finish] for a in range(N))
            for dst,k in zip(commands[1:],orders,strict=True): dst.extend([k]*N)
    expected=[]
    here=starts
    for words in commands:
        here=[goal[a,j] for a,j in zip(here,words,strict=True)]
        assert all(w==here[i-i%N] for i,w in enumerate(here))
        expected.append(here)
    return starts,commands,expected


def timeline(rows,tag):
    starts,_,expected=histories()
    assert len(rows)==sum(map(len,SCHEDULES.values()))
    before={}
    for phase,indices in SCHEDULES.items():
        events=[q for q in rows if q["branch"]==phase]
        assert tuple(q["leg"] for q in events)==indices
        right=[True]*CASES
        previous=[0]*CASES
        limit=0
        for q in events:
            j=q["leg"]
            if j==4:
                if phase=="one":before=q
                assert {**q,"branch":"one"}==before
            guesses=u.letters(q["answer"],CASES)
            where=u.letters(q["station"],CASES)
            wrong=b.faults(q["mistake"])
            assert all(0<=k<=j and (k==a if a else k==0 or k>limit)for k,a in zip(wrong,previous,strict=True))
            assert all(w==h if k==0 else w!=h if k==j else True
                       for w,h,k in zip(where,expected[j-1],wrong,strict=True))
            correct=[x==y for x,y in zip(guesses,starts,strict=True)]
            right=[x and y for x,y in zip(right,correct,strict=True)]
            successes=[int(a and not k) for a,k in zip(right,wrong,strict=True)]
            yield dict(**tag,schedule=phase,leg=j,answer=sum(correct),all_answers=sum(right),travel=wrong.count(0),
                       complete=sum(successes),identity=c.code(successes),tied=guesses.count(N))
            previous,limit=wrong,j


def check(t):
    key=lambda x:(x["learner"],x["seed"],x["arm"])
    control={(v["learner"],v["seed"]):v for v in table("anchorline","fits") if v["arm"]=="feedback"}
    old={(v["learner"],v["seed"],v["mode"]):v for v in table("anchorline","ends")
         if v["arm"]=="feedback" and v["branch"]=="ask"}
    fresh=c.seal(histories())
    practice_key=c.seal(practice())
    found,done,exams=set(),{},{}
    for z in t["fits"]:
        f,i,a=k=key(z)
        assert k not in found and f in FAMILIES and i in (1,2,3) and a in ARMS
        found.add(k)
        ref=control[f,i]
        for p in ("initial","source","root","train","total","states"):assert z[p]==ref[p],p
        assert z["train"]==practice_key and z["paths"]==fresh
        if not z["done"]:continue
        assert z["replay"]==10 and z["parity"]==1
        older=[v for v in t["old"] if key(v)==k]
        assert tuple(q["split"] for q in older)==c.SETS
        safe=True
        for row,part in zip(older,c.deck(),strict=True):
            vals=u.letters(row["answers"],len(part))
            assert row["correct"]==sum(x==y for x,(_,_,y) in zip(vals,part,strict=True))
            safe &= (len(part)-row["correct"])*100<=len(part)*2
        for mode in TYPES:
            tag=dict(learner=f,seed=i,arm=a,mode=mode)
            subset=lambda kind:[q for q in t[kind] if key(q)==k and q["mode"]==mode]
            legacy=list(b.split(subset("answers"),tag))
            t["original"].extend(legacy)
            orig={(v["branch"],v["leg"]):v for v in legacy}
            first,last=orig["ask",4],orig["ask",32]
            causal=(min(orig["donor",4]["donor"],orig["donor",32]["donor"])*5>=4*CASES and
                    (last["origin"]-orig["clear",32]["origin"])*5>=CASES)
            previous=all(v["through"]*4>=3*CASES and v["origin"]*10>=9*CASES and v["also_first"]*10>=7*CASES
                         for v in (orig["travel",32],last)) and first["origin"]*10>=9*CASES
            scores=list(timeline(subset("challenge"),tag))
            t["scores"].extend(scores)
            passed=True
            for schedule in SCHEDULES:
                parts=[x for x in scores if x["schedule"]==schedule]
                end=parts[-1]
                passed &= (min(v["answer"] for v in parts)*10>=9*CASES and end["travel"]*4>=3*CASES
                           and end["complete"]*10>=7*CASES)
                exams[f,i,a,mode,schedule]=end
            item=dict(**tag,retained=int(safe),causal=int(causal),original=int(previous),fresh=int(passed),
                      legacy_joint=last["also_first"],base_joint=old[f,i,mode]["also_first"],
                      quiet=exams[f,i,a,mode,"quiet"]["complete"],one=exams[f,i,a,mode,"one"]["complete"],
                      four=exams[f,i,a,mode,"four"]["complete"],success=int(safe and previous and causal and passed))
            t["results"].append(item)
            done[f,i,a,mode]=item
    for f in FAMILIES:
        for mode in TYPES:
            for i in (1,2,3):
                if not all((f,i,a,mode) in done for a in ARMS):continue
                for sched in SCHEDULES:
                    aa,bb=[u.letters(exams[f,i,a,mode,sched]["identity"],CASES)for a in ARMS]
                    assert set(aa+bb)<={0,1}
                    repairs=sum(y>x for x,y in zip(aa,bb,strict=True))
                    spoils=sum(x>y for x,y in zip(aa,bb,strict=True))
                    t["paired"].append(dict(learner=f,seed=i,mode=mode,schedule=sched,side=sum(aa),
                                  through=sum(bb),repairs=repairs,spoils=spoils,gain=repairs-spoils))
            delta=[z for z in t["paired"] if z["learner"]==f and z["mode"]==mode]
            if len(delta)==9:
                gain=sum(z["gain"] for z in delta if z["schedule"]=="four")
                smallest=min(z["gain"] for z in delta)
                through=all(done[f,i,"through",mode]["success"] for i in (1,2,3))
                side=all(done[f,i,"side",mode]["success"] for i in (1,2,3))
                t["choices"].append(dict(learner=f,mode=mode,gain=gain,worst=smallest,
                    side=int(side),through=int(through),lesson=int(through and 10*gain>=3*CASES and 100*smallest>=-2*CASES)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for name in RECORDS:t[name]=list(table("anchorliner",name))
    assert t["fits"]
    check(t)
    for name in MEASURES:assert t[name]==list(table("anchorliner",name)),name
    print("ANCHORLINER",len(t["fits"]),len(t["results"]),t["choices"])
