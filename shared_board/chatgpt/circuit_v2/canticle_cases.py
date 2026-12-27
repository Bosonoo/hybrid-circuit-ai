"""CANTICLE. Same item, different reasons. Aligned versus within-item shuffled prompts.
Content is synthetic throughout. Targets stay identical at every training step.
"""
from pathlib import Path
import sys,random,hashlib
from collections import defaultdict,Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as prior
import storyfork_cases as test
from brocade_verify import pattern,Lexicon,STEPS
from brocade_cases import pin,TALE
from brocade_events import SCENES

ARMS=("random","linked")
TOPICS={
  "lamp":(("a letter in the dark","a reader who needs more light"),
          ("a bird made of wood","a small toy lost under a seat"),
          ("the dancers at rehearsal","people looking for marks on the stage")),
  "rope":(("a boat with a hook","a child who cannot reach a boat"),
          ("a bucket down a pit","workers looking into a hole"),
          ("twins dropping sticks","a bundle that keeps falling apart")),
  "drum":(("dancers out of step","a dance without a steady beat"),
          ("a song the marchers missed","a long line with music at the front"),
          ("a turn in the parade","children who may miss the bend")),
  "camera":(("a bird with a special tail","a quick visit from a bird"),
            ("a singer who cannot come","one person missing from rehearsal"),
            ("a castle made of paper","a model about to be taken down")),
  "blanket":(("a puppy on a cold floor","a little dog that is cold"),
             ("a coat soaked by rain","a wet visitor at a concert"),
             ("a baby in the wind","a little one who cannot sleep")),
  "map":(("a missed turn on the way to the fair","a family going the wrong way"),
         ("a path for some walkers","a group unsure which way to walk"),
         ("a friend across town","a visit to an unknown street")),
  "flute":(("a singer who forgot a song","someone trying to remember the opening notes"),
           ("a band running late","a crowd waiting for a concert"),
           ("a musician learning a tune","a student who needs another listen")),
  "clock":(("an argument about when to start a play","actors unsure of the time"),
           ("a visitor catching a bus","a traveller worried about being late"),
           ("children waiting for a turn","young performers due to start at twelve")),
  "card":(("a message left behind","a note for someone about to leave"),
          ("guests looking for a meeting point","people who cannot find the entrance"),
          ("a sister coming home","a boy waiting for his sister")),
  "kite":(("a family lost in the crowd","parents looking for a meeting spot"),
          ("a question about the breeze","children curious about the wind"),
          ("friends separated in a crowd","a group who cannot find each other")),
  "hat":(("a visitor facing the sun","a game in the afternoon glare"),
         ("a child beside bright water","eyes hurt by light from the water"),
         ("a player in the heat","a hot athlete who needs to rest")),
  "whistle":(("players who keep talking","a game waiting to start"),
             ("a dog that wandered off","a lost pet near a crowd"),
             ("children far apart","news for children across a field")),
}
assert list(TOPICS)==list(SCENES)
assert sum(len(s)for r in TOPICS.values()for s in r)==72
FOCUS=(" I want it to be about "," Include "," The trouble concerns "," The theme is ")
CONTEXT=(" The problem is this. "," Here is what happens first. "," Use this problem. ")


@lru_cache(maxsize=3)
def plan(i):
    # A row is a pair of histories with the same incident and different owners or places.
    # Shuffle only the added cue. Both arms have exactly the same histogram of cues
    # per object. Independent assignment can occasionally give a correct cue.
    rng=random.Random(903001+4529*i)
    cases=defaultdict(list)
    keep={}
    for j in range(1,STEPS+1):
        twins=prior.train(i,j,"mixed")[:2]
        a,b=[next(t for t in u if t[2]==TALE)for u in twins]
        assert a[:2]==b[:2] and a[3][0]==b[3][0]
        item=a[3][0]
        lessons=SCENES[item].lessons
        n,=[k for k,(problem,action,outcome)in enumerate(lessons)if problem in a[1]]
        mode=(j-1)%5
        if not mode:
            keep[j]=(item,n,n,"","")
            continue
        if mode in (1,4):extra=rng.choice(CONTEXT)+lessons[n][0]
        else:extra=rng.choice(FOCUS)+TOPICS[item][n][mode-2]+"."
        cases[item].append((j,n,extra))
    for item,series in sorted(cases.items()):
        swap=series.copy()
        rng.shuffle(swap)
        for (j,n,line),(_,other,sham)in zip(series,swap,strict=True):
            keep[j]=(item,n,other,sham,line)
    assert len(keep)==STEPS
    return keep


def train(i,j,arm):
    assert arm in ARMS
    x,n,k,random_text,meaning=plan(i)[j]
    suffix=meaning if arm=="linked"else random_text
    batch=prior.train(i,j,"mixed")
    for who in range(2):
        chain=batch[who]
        batch[who]=tuple((a[0]+suffix,*a[1:])if a[2]==TALE else a for a in chain)
    return batch


def held(i):
    # Network evaluation never receives the cue group or the index.
    return pin((test.deck(i),prior.test(i)))


def audit(i,home=None):
    lex=Lexicon(home,i)if home else None
    data=plan(i)
    non=[row for row in data.values()if row[-1]]
    assert len(non)==512 and len(data)==640
    assert Counter((k,r)for k,_,_,r,v in non)==Counter((k,v)for k,_,_,r,v in non)
    assert {k for k,_,_,_,_ in non}==set(TOPICS)
    assert all(0<=n<3 for k,n,s,r,v in non)
    violations=sum(n!=s for k,n,s,r,v in non)
    assert 250<=violations<=420
    held_lines={u for _,_,_,prompts,_,_ in test.deck(i)for questions in prompts.values()for u in questions}
    assert not any(r in test.CUES[k][n][1]for k,n,_,_,r in non)
    info=[]
    for arm in ARMS:
        h=hashlib.sha256()
        e=hashlib.sha256()
        words=Counter()
        seen=live=length=0
        for j in range(1,STEPS+1):
            rows=train(i,j,arm)
            h.update(pin(rows).encode())
            before=prior.train(i,j,"mixed")
            for u,v in zip(rows,before,strict=True):
                assert len(u)==len(v)
                for a,b in zip(u,v,strict=True):
                    assert a[1:]==b[1:]
                    if a[2]==TALE:
                        assert a[0].startswith(b[0])and a[0]not in held_lines
                        assert pattern.findall(a[0]).count(a[3][0])==1 and len(pattern.findall(a[0]))<=52
                        seen+=1
                    else:assert a==b
                if lex:
                    tape=lex.package(u)
                    e.update(pin(tape).encode())
                    assert len(tape[0])<=288
                    words.update(tape[0])
                    live+=len(tape[0])
                    length=max(length,len(tape[0]))
        assert seen==1280
        info.append((h.hexdigest(),e.hexdigest(),words,live,length))
    assert info[0][2:4]==info[1][2:4]
    print("CANTICLE",i,"trials",len(non),"inconsistent",violations,"pieces",info[0][3],
          "max",[v[4]for v in info],"deck",held(i))
    print("hashes",repr((held(i),info[0][0],info[0][1],info[1][0],info[1][1])),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):audit(i,Path(sys.argv[1])if len(sys.argv)>1 else None)
