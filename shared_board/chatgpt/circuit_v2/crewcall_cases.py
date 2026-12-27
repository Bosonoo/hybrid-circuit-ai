"""CREWCALL. Each held-out history has an opposite with the same vocabulary."""
from itertools import combinations,product
from collections import Counter
import random
from grover_cases import seal

# IDs index randomly initialised rows. No ordinal number is a feature.
ACTORS="Ari Bev Cal Dia Eli Fay Gus Hal Ivy".split()
ITEMS="bell drum horn lamp torch candle pen chalk pencil".split()
VERBS="rings beats blows switches_on shines lights writes_with marks_with draws_with".split()
EFFECTS="sound light mark".split()
PROMPTS=("who","scene")
WORDS=tuple(ACTORS+ITEMS+VERBS+EFFECTS+list(PROMPTS)+["."])
assert len(set(WORDS))==len(WORDS)==33
END=32
ARM=("rc","raw","shuffled","gru","plain")
N=32000
FREQ=100
SAVES=(100,1000,4000,8000,12000,16000,24000,32000)
SALT=938104
SPLITS=("practice","monitor","binding","outside")
def families():
    rng=random.Random(SALT)
    actors=rng.sample(range(9),9)
    slots=[rng.sample(range(3),3)for _ in range(3)]
    training=[]
    mon=[]
    held=[]
    for b in range(3):
        people=actors[3*b:3*b+3]
        common=[[3*k+j for j in slots[k] if j!=slots[k][b]]for k in range(3)]
        fresh=[3*k+slots[k][b]for k in range(3)]
        sets=[]
        for u,v in combinations(range(3),2):
            sets.append(list(product(common[u],common[v])))
        # Two distinct aims per pairing. Across its two teams each actor
        # encounters every allowed device. Cover each tool pair at most once.
        teams=list(combinations(sorted(people),2))
        for _ in range(50000):
            order=rng.sample(range(3),3)
            rows=[]
            for i,team in enumerate(teams):
                for k in order:
                    if k!=order[i]:rows.append((team,rng.choice(sets[k])))
            if len({pair for _,pair in rows})<len(rows):continue
            seen={(p,q)for team,pair in rows for p in team for q in pair}
            if len(seen)==18:break
        else:raise AssertionError("no balanced design")
        training.extend(rows)
        seen={t for _,t in rows}
        for i,team in enumerate(teams):
            rest=[t for t in sets[order[i]]if t not in seen]
            assert rest
            mon.append((team,rng.choice(rest)))
            for pair in combinations(fresh,2):held.append((team,pair))
    # Fresh combinations of teams across bands. All individual bindings
    # previously appeared somewhere, with one common item per device type.
    outside=[]
    for b,j in combinations(range(3),2):
        k=3-b-j
        for n,(p,q)in enumerate(product(actors[3*b:3*b+3],actors[3*j:3*j+3])):
            x,y=list(combinations(range(3),2))[n%3]
            outside.append((tuple(sorted((p,q))),(3*x+slots[x][k],3*y+slots[y][k])))
    ans=[training,mon,held,outside]
    for g in ans:rng.shuffle(g)
    return ans


def examples(family,flip=False):
    team,pair=family
    assert len(set(team))==len(set(pair))==2 and pair[0]//3!=pair[1]//3
    for order,exchange,effect,ask in product(range(2),repeat=4):
        names=team[::1-2*order]
        things=pair[::1-2*(exchange^order)]
        tool=pair[effect^flip]
        owner=names[things.index(tool)]
        # Natural compact contacts. The final two are desired effect and question.
        x=(names[0],9+things[0],names[1],9+things[1],27+pair[effect]//3,30+ask)
        y=(owner,18+tool,9+tool,END)if ask else(owner,END)
        yield x,y


def deck(shuffle=False):
    bad=set(random.Random(SALT+414).sample(range(18),9))if shuffle else set()
    return [[z for j,f in enumerate(cases) for z in examples(f,k==0 and j in bad)]
            for k,cases in enumerate(families())]


def check():
    q=deck()
    fake=deck(True)
    assert [len(rows)for rows in q]==[288,144,432,432]
    assert len({x for rows in q for x,y in rows})==sum(map(len,q))
    assert all(x==v for (x,y),(v,w)in zip(q[0],fake[0],strict=True))
    assert sum(y!=w for (x,y),(v,w)in zip(q[0],fake[0]))==144 and q[1:]==fake[1:]
    assert Counter(y for _,y in fake[0])==Counter(y for _,y in q[0])
    def pairs(rows):return {x[j:j+2]for x,y in rows for j in (0,2)}
    a,b,c,d=map(pairs,q)
    assert len(a)==54 and len(c)==27 and b<=a and d<=a and not a&c
    assert set(v for x,y in q[0]for v in x+y)==set(range(len(WORDS)))
    for trial in q:
        for j in range(0,len(trial),16):
            rows=trial[j:j+16]
            for i,(x,y)in enumerate(rows):
                assert x[-1]==30+i%2 and y[-1]==END
                assert x[x.index(y[0])+1]-9 in range(9)
                t=x[x.index(y[0])+1]-9
                assert 27+t//3==x[-2]
                if x[-1]==31:assert y==(y[0],18+t,9+t,END)
                assert y[0]!=rows[i^4][1][0] and y[0]==rows[i^8][1][0]
                assert y[0]!=rows[i^2][1][0]and y[0]==rows[i^1][1][0]
    return [seal(z)for z in q]+[seal(fake[0])]

EXPECTED=('44ec03eb1a1cdb5c7086027b6ace183d92c3350e248c77fd4af19e4487eee39f',
          'b6841cce436de9d1a338657c59330239cfcbaed457e3af92003de228ff3c6585',
          '79264c54dcdbbc49415a65b88be65c5948d26910d3e1c3267f0b59f7612802ac',
          '9f5ba17484b5b162b1133f1ce9a663bded94ab59e026aa71c0d79b37c898f4b8',
          'afd25aadf2655e1eacaca93ad5c35e5220043fc9944f047e0dc472fa4913e6f3')

def serial(seq):
    code=0
    for z in reversed(seq):
        assert 0<=z<=33
        code=34*code+z
    return code


def unpack(code):
    assert type(code)==int and 0<=code<34**4
    seq=tuple((code//(34**j))%34 for j in range(4))
    stop=seq.index(END)+1 if END in seq else 4
    return seq[:stop]


def tally(keys,codes):
    assert len(keys)==len(codes)and len(keys)%16==0
    answers=[unpack(v) for v in codes]
    gold=[r[1]for r in keys]
    hits=[a==y for a,y in zip(answers,gold,strict=True)]
    who=hits[::2]
    scene=hits[1::2]
    n=len(hits)//2
    both=[a and b for a,b in zip(who,scene,strict=True)]
    assert all(len(t)==2+j%2*2 for j,t in enumerate(gold))
    scenes=answers[1::2]
    ok1=[a[0]==y[0]for a,y in zip(scenes,gold[1::2],strict=True)]
    ok2=[len(a)>=3 and a[1:3]==y[1:3]for a,y in zip(scenes,gold[1::2],strict=True)]
    unpaired=sum(int(r[0][0]!=r[1][0])for r in zip(answers[::2],scenes,strict=True))
    flips=0
    stuck=0
    for j in range(len(answers)):
        if j&4:continue
        x,y=answers[j],answers[j^4]
        assert gold[j][0]!=gold[j^4][0]
        flips+=int(hits[j]and hits[j^4])
        stuck+=int(x[0]==y[0]and x[0]<33)
    plain=sum(all(hits[j:j+16])for j in range(0,len(hits),16))
    return dict(den=n,hit=sum(hits),who=sum(who),scene=sum(scene),both=sum(both),
        who_only=sum(who)-sum(both),scene_only=sum(scene)-sum(both),
        actor=sum(ok1),action_item=sum(ok2),actor_only=sum(x and not y for x,y in zip(ok1,ok2)),
        item_only=sum(y and not x for x,y in zip(ok1,ok2)),different=unpaired,
        swap=flips,stuck=stuck,groups=plain,stops=sum(END in z for z in answers),
        ties=sum(33 in z for z in answers))


def marks(curve,tests):
    assert [v["step"]for v in curve]==list(range(0,N+1,FREQ))
    mastered=lambda v:v["practice"]>=286
    high=lambda v:mastered(v)and v["monitor"]>=130
    def first(f):
        return next((j for j in range(len(curve)-2)if all(f(z)for z in curve[j:j+3])),None)
    i=first(mastered)
    j=first(high)
    low=i is not None and all(v["monitor"]<=72 for v in curve[i:i+3])
    stable=all(high(z)for z in curve[-3:])
    delayed=low and stable and j is not None and FREQ*(j-i)>=1000
    def passed(t):
        n=t["den"]
        return int(10*t["hit"]>=18*n and 10*min(t["scene"],t["both"])>=9*n
                   and 80*t["groups"]>=7*n)
    binding,outside=[passed(tests[p]) for p in SPLITS[2:]]
    return dict(mastery=i*FREQ if i is not None else -1,cross=j*FREQ if j is not None else -1,
        low=int(low),late=int(delayed),steady=int(stable),binding=binding,outside=outside,
        practice=curve[-1]["practice"],monitor=curve[-1]["monitor"],
        dips=sum(not mastered(v)for v in curve[i:])if i is not None else -1,
        floor=min((v["floor"]for v in curve[i+1:]),default=-1)if i is not None else -1,
        who=curve[-1]["monitor_who"],scene=curve[-1]["monitor_scene"],
        transferred=int(binding and outside),passed=int(delayed and binding and outside))
