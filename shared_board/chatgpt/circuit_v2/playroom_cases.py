"""PLAYROOM. Independent and purpose-aligned demonstrations at identical exposure."""
from pathlib import Path
import sys,random
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midscene_cases as base
import playroom_world as world
from midscene_cases import extra,course,game,pin,Lexicon,N,SLOTS,STEPS,c,old,EXCLUDE,pattern
from playroom_world import ITEMS,SET
from brocade_events import START,END
from seedbed_cases import PANELS,cases
from midscene_tests import tests

ARMS=("mixed","aligned")
SPECIAL=tuple(j for j in range(1,STEPS+1)if extra(j))
# 20 pairs per object. Within each combination, exactly half crossed in Mixed.
PATTERNS=((0,1),)*8+((0,2),)*6+((1,2),)*6
REQUEST=(
    "Write a short story about the ~. Show how the owner can @ there.",
    "Tell a story about the ~. Help the owner @.",
    "I want a tale about the ~. Have the owner @ at that place.",
    "Tell me a story about the ~. First I thought we should %. Instead @.",
    "Write a story about the ~. The aim is to @. Ignore the idea to %.",
    "I considered asking you to %. Write a story about the ~. Have the owner @.",
    "Write a short story about the ~. Have the owner @. I changed my mind about asking you to %.",
    "Make a story about the ~. Show its owner helping to @."
)
STARTS=("It happened at the + one afternoon.","At the +, * had a chance to help.",
        "* was at the + with the ~.","At the +, * saw a problem.",
        "A visitor asked * for help at the +.","One morning at the +, * came to help.")


@lru_cache(None)
def order(i):
    assert i in (1,2,3)
    rng=random.Random(3321801+1849*i)
    series=[]
    for obj in ITEMS:
        deck=list(enumerate(PATTERNS))
        rng.shuffle(deck)
        for k,(left,right)in deck:
            # At each object the goals, alternative words, response and story opening
            # are the same in both arms. Only correspondence is disturbed.
            series.append((obj,left,right+(ITEMS[obj][1]if right==2 else 0),k%2,k//2%2))
    rng.shuffle(series)
    assert len(SPECIAL)==len(series)==240
    return dict(zip(SPECIAL,series,strict=True))


@lru_cache(None)
def work(i,j):
    item,a,b,cross,contrast=order(i)[j]
    pair,bit=ITEMS[item]
    r=random.Random(44184421+147127*i+809*j)
    other=r.choice([obj for obj in ITEMS if obj not in pair and frozenset((obj,item))not in EXCLUDE])
    facts,roles,_=r.choice(list(c.block(r,r.sample(c.PEOPLE[:-8],2),r.sample((item,other),2),
                                         r.sample(c.SITES[:-8],2),False,False,False)))
    if roles[0][0]!=item:roles.reverse()
    name,rest=roles
    assert name[0]==item and rest[0]==other
    first,middle,last=r.choice(STARTS),r.choice(START),r.choice(END)
    style=0 if b==1 and not contrast else r.choice((3,4,5,6)if contrast else (0,1,2,7))
    use=r.sample((a,b),2)
    branches=[]
    for left,right in (use,use[::-1]):
        u,v=SET[pair][left],SET[pair][right]
        assert u.acts[bit] and v.acts[bit]
        cue=REQUEST[style].replace("~",item).replace("@",u.goal).replace("%",v.goal)
        text=" ".join((first,u.problem,middle.replace("@",u.acts[bit]),u.end,last))
        request=(cue,text,c.TALE,name,())
        where=("Where is the "+other+" now? Answer with just the place.","+","place",rest,())
        branches.append((*facts,request,where))
    independent=[]
    for k,(intro,req,where)in enumerate(branches):
        line=branches[k^cross][1][0]
        independent.append((intro,(line,*req[1:]),where))
    return tuple(independent),tuple(branches)


def batch(i,j,arm):
    result=game.batch(i,j,"vary")
    assert arm in ARMS
    if extra(j):
        assert not any(q[2]==c.TALE for t in result for q in t)
        result[2:4]=work(i,j)[ARMS.index(arm)]
    return result


def training(i,j,lex,arm):
    b=batch(i,j,arm)
    rows=[lex.package(t)for t in b]
    width=max(len(z[0])for z in rows)
    if extra(j):
        twin=work(i,j)[1-ARMS.index(arm)]
        width=max(width,max(len(lex.package(t)[0])for t in twin))
    size=(width+31)//32*32
    assert size<=384 and len(b)==N and all(1<=len(t)<=SLOTS for t in b)
    assert all(len(lex.pieces(req)[0])<=128 and len(pattern.findall(req[0]))<=52 for t in b for req in t)
    return b,rows,size


def audit(i,lex):
    deny={u[5]for u in game.deck()}|{u["base"]for p in PANELS for u in cases(p)}
    deny.update(t["turns"][0][1]for p in ("earlier","fresh","plain")for t in tests(i,p))
    import playroom_trials as trial
    deny.update(r["start"]for p in trial.PANELS for r in trial.play(p))
    cues={r["ask"]for p in trial.PANELS if p!="check"for r in trial.play(p)}
    seen=set()
    tallies=[Counter(),Counter()]
    kinds=Counter();material=[[],[]];swaps=0
    for j in range(1,STEPS+1):
        data=[training(i,j,lex,a)for a in ARMS]
        samples,aligned=data[0][0],data[1][0]
        assert samples[:2]+samples[4:]==aligned[:2]+aligned[4:]
        if extra(j):
            item,a,b,mix,dual=order(i)[j]
            assert samples[2][0]==samples[3][0]==aligned[2][0]and samples[2][0][0]not in deny
            assert samples[2][1][1]!=samples[3][1][1]
            for pos in (2,3):
                assert samples[pos][1][0]==aligned[pos^mix][1][0]and samples[pos][1][0]not in cues
                seen.add(samples[pos][1][0])
                assert samples[pos][1][1:]==aligned[pos][1][1:]
                assert samples[pos][2]==aligned[pos][2]
                assert Counter(pattern.findall(samples[2][1][0]))==Counter(pattern.findall(samples[3][1][0])) or not dual
            assert samples[2][1][0]!=samples[3][1][0]
            kinds[(item,a,b,mix)]+=1
            swaps+=mix
        for k,(b,arr,w)in enumerate(data):
            n=tallies[k];n["ticks"]+=len(b)*w
            material[k].append(dict(samples=[pin(b)]+[pin(z)for z in arr]))
            for row,(s,(x,y,g,l))in enumerate(zip(b,arr,strict=True)):
                n["live"]+=len(x);n["pieces"]+=sum(t>=0 for t in y)
                if extra(j)and row in (2,3):
                    n["ordinary"]+=sum(t>=0 and p==1 for t,p in zip(y,l,strict=True))
                    n["stories"]+=1
                else:n["game"]+=sum(t[2]==c.TALE for t in s)
        assert tallies[0]==tallies[1]
    assert {r["ask"]for r in trial.play("check")}<=seen
    assert swaps==120 and all(kinds[u,v,w,1-d]==n for (u,v,w,d),n in kinds.items())
    assert tallies[0]["stories"]==480 and tallies[0]["game"]==1280
    values=tuple(tallies[0][k]for k in ("ticks","live","pieces","ordinary"))
    print(i,tuple(course(r)for r in material),values,flush=True)


if __name__=="__main__":
    for i in (1,2,3):audit(i,Lexicon(Path(sys.argv[1]),i))
