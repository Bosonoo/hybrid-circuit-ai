"""Balanced diversity revision. Teacher inputs only. No variation in symbol marginals."""
from pathlib import Path
import sys,random
from collections import Counter
from itertools import chain
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crewcall_cases as c

VERSIONS=("fixed","team","rich")
VARIANTS=192
SEED=8358241


def bags(families):
    numbers=[set(team) for team,pair in families]
    parts=[]
    for a in range(9):
        group=sorted(set().union(*(z for z in numbers if a in z)))
        assert len(group)==3
        if group not in parts:parts.append(group)
    assert len(parts)==3
    return [[p for p,(team,pair)in enumerate(families)if set(team)<=set(band)]for band in parts]


def make(seed):
    assert seed in (1,2,3) and tuple(c.check())==c.EXPECTED
    start,monitor,held,fresh=c.families()
    # Build only from the observed attachment vocabulary and the frozen train/monitor split.
    # The independent panels are used in the audit only.
    groups=bags(start)
    assert all(len(q)==6 for q in groups)
    rng=random.Random(SEED+26099*seed)
    source=[v[0] for v in start]
    allrows={v:[] for v in VERSIONS}
    for k in range(VARIANTS):
        if not k:
            for v in allrows:allrows[v].append(list(start))
            continue
        drawn={v:list(start) for v in allrows}
        for members in groups:
            original=[start[j][1] for j in members]
            # Distribute exactly the six original instrument pairs over the same teams.
            paired=rng.sample(original,6)
            for j,pair in zip(members,paired,strict=True):
                drawn["team"][j]=source[j],pair
            # Independently remix the devices, retaining all pair-of-effect counts.
            for _ in range(9999):
                tasks=list(paired)
                by_cat=[[]for _ in c.EFFECTS]
                for pair in tasks:
                    for instrument in pair:by_cat[instrument//3].append(instrument)
                for sub in by_cat:rng.shuffle(sub)
                tmp=[]
                for j,item in zip(members,tasks,strict=True):
                    changes=tuple(by_cat[v//3].pop() for v in item)
                    tmp.append((source[j],changes))
                if len(set(tmp))==6 and not set(tmp)&set(monitor):break
            else:raise AssertionError("no legal assignment")
            for j,pair in zip(members,tmp,strict=True):
                drawn["rich"][j]=pair
        # Same ordering permutation, identical actor at every input position.
        order=rng.sample(range(18),18)
        for v in allrows:
            allrows[v].append([drawn[v][j] for j in order])
    # No exam rows are offered here.
    return allrows


def curriculum(seed):
    r=random.Random(SEED+26099*seed+1)
    course=list(chain.from_iterable(r.sample(range(VARIANTS),VARIANTS) for _ in range(c.N//VARIANTS+1)))[:c.N]
    assert max(Counter(course).values())-min(Counter(course).values())==1
    return course


def flatten(groups):
    return [item for f in groups for item in c.examples(f)]


def marginals(groups):
    cases=flatten(groups)
    return [Counter(line[ix] for line,_ in cases) for ix in range(6)]+[
        Counter(y[ix]for _,y in cases if ix<len(y)) for ix in range(4)]


def audit(seed,allrows=None):
    if allrows is None:allrows=make(seed)
    start,monitor,hold,teams=c.families()
    practice=set(start)
    hidden=set(monitor+hold+teams)
    original=marginals(start)
    def attachments(rows):return {(a,b) for names,tools in rows for a in names for b in tools}
    def effects(rows):return [(a,(b[0]//3,b[1]//3))for a,b in rows]
    used=attachments(practice)
    assert len(used)==54
    stats={}
    time=curriculum(seed)
    for name,decks in allrows.items():
        union=set(chain.from_iterable(decks))
        assert practice<=union and not union&hidden and attachments(union)==used
        assert {a for a,b in union}=={a for a,b in start}
        for j,sub in enumerate(decks):
            assert len(set(sub))==len(sub)==18 and marginals(sub)==original
            assert list(a for a,b in sub)==list(a for a,b in allrows["fixed"][j])
            if name!="rich":
                assert Counter(b for a,b in sub)==Counter(b for a,b in start)
            else:
                assert effects(sub)==effects(allrows["team"][j])
        n=sum(len(set(y) & practice) for y in decks)
        freq=Counter(f for j in time for f in decks[j])
        stats[name]=dict(seed=seed,course=name,groups=len(union),batches=len(set(tuple(sorted(q)) for q in decks)),
            examples=16*len(union),original=n,episodes=c.N*288,unique_teams=len({a for a,b in union}),
            pairs=len({b for a,b in union}),least=min(freq.values()),most=max(freq.values()),
            plan=c.seal(decks),order=c.seal(time),held=c.seal(c.EXPECTED))
    assert [stats[x]["groups"]for x in VERSIONS]==[18,54,99]
    return stats


if __name__=="__main__":
    for i in (1,2,3):
        doc=audit(i)
        print("CREWCALLR",i,c.seal(doc),[(z["groups"],z["pairs"],z["batches"]) for z in doc.values()])
