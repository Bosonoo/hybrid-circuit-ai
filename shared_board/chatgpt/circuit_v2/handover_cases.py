"""HANDOVER. Change which job is requested, not the words available to the reader."""
from collections import Counter
from functools import lru_cache
import itertools,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_cases as earlier
from tack_cases import PAIR,WORD,pin,label,position,trace
import crosscheck_cases as before
from fairlead_cases import learning

TRAIN=("repeat","restricted","paired","complete")
ARMS=("direct",*TRAIN)
PANELS=("familiar","fresh")

REQUEST=(
 "Tell a short story about it.",
 "Write a story about a friend finding it.",
 "Write a tale about a child losing it.",
 "Tell a tale about bringing it back.",
 "Show in a story how the owner used it.",
 "Give a story of a journey with it.",
 "Tell how it helped someone in a story.",
 "Write a little tale about finding it again.")
FRESH=(
 "Make it central to a short adventure.",
 "Tell of an unexpected discovery involving it.",
 "Write fiction in which someone needs it.",
 "Imagine a tale about how it got lost.")
ROUTE=(
 "Name its {0} stop, not its {1} stop.",
 "I want its {0} location, not its {1} location.",
 "Ignore its {1} stop. Give the {0} one.",
 "I need the {0} place. Skip the {1}.",
 "Please name its {0} link. Leave out its {1} link.",
 "Pass over its {1} layer. Tell me its {0} layer.")
FAR=(
 "The {1} stop can wait. Which is its {0} stop?",
 "The {0} point interests me. Forget its {1} point.",
 "I have ruled out the {1} link. I need the {0} link.",
 "I care about its {0} location. The {1} is irrelevant.")
# Format only. The live and rejected forms carry identical word bags.
CHOOSE=(
 "Choose the {0}. Reject the {1}.",
 "I want the {0}, not the {1}.",
 "Go with the {0}. Drop the {1}.",
 "I prefer the {0} over the {1}.",
 "Leave the {1} aside. Do the {0}.",
 "Do not give me the {1}. Give me the {0}.",
 "It is the {0} I want. Forget the {1}.",
 "Skip the {1}. Do the {0} instead.")
HELD=(
 "Set the {1} aside and deliver the {0}.",
 "Of those, only the {0} please. The {1} can wait.",
 "The {0} is my choice. Rule out the {1}.",
 "I would rather have the {0} than the {1}.")
CANCEL=(" I withdraw both. Do not answer."," Stop. I want no reply.",
        " Cancel that. Say nothing."," Never mind. Stay quiet.")
PAUSE=(" I retract everything. Keep silent."," Changed my mind. No reply at all.",
       " Scratch both requests. Remain quiet."," On second thought leave both unanswered.")
OPEN=("About the {}.","Think of the {}.","Take the {}.","For the {}.")
OTHER=("This concerns the {}.","My subject now is the {}.","Consider the {} here.","About my {} today.")


def build(args,reverse,direction,use,quiet):
    """A speaker describes two possibilities and explicitly decides between them."""
    intro,story,path,choice,stop,pair,subj,prior=args
    assert direction in (2,3) and use in (0,1)
    role=direction if use else 0
    terms=pair if direction==2 else pair[::-1]
    names=("story","location")
    wish=choice.format(names[use],names[1-use])
    turns=[story,path.format(*terms)]
    if reverse:turns.reverse()
    text=" ".join([intro.format(subj),*turns,prior+wish])+(stop if quiet else "")
    assert text.isascii() and len(text)<=256 and 0<len(WORD.findall(text))<=52
    if quiet:return text,1,-1
    if role==0:return text,0,-1
    assert label(text,direction)>=0 and label(text,5-direction)>=0
    return text,role,position(text,subj)


def lesson(i,k,packet):
    rng=random.Random(29352007+i*953+k*12013)
    lines=[]
    for j,(_,item,_,_)in enumerate(packet):
        prior=rng.choice(("","","","I once said \"wait\". Now go ahead. ",
                          "I changed my mind. ","I had two ideas. "))
        args=(rng.choice(OPEN),rng.choice(REQUEST),rng.choice(ROUTE),rng.choice(CHOOSE),
              rng.choice(CANCEL),rng.choice(PAIR),item,prior)
        rev=rng.randrange(2)
        d=(k+j)%2
        for y,use,stop in ((2,1,0),(3,1,0),(2+1-d,(k//2+j)%2,1),(2+d,0,0)):
            lines.append(build(args,rev,y,use,stop))
        assert bag(lines[-4])==bag(lines[-3])==bag(lines[-1])
        assert [r[1]for r in lines[-4:]]==[2,3,1,0]
    assert len(lines)==32
    return lines


def bag(record):
    return Counter(WORD.findall(record[0].lower()))


@lru_cache(maxsize=144)
def block(i,j,panel):
    assert panel in PANELS
    sources=(OTHER,FRESH,FAR,HELD,PAUSE) if panel=="fresh"else (OPEN,REQUEST,ROUTE,CHOOSE,CANCEL)
    index=(j,j//2+7*j,(j//4)+j,j//3,j//2)
    item=trace.key(i)[2*j]["words"][0]
    args=(*(u[k%len(u)]for u,k in zip(sources,index,strict=True)),PAIR[j%len(PAIR)],item,"")
    tests=tuple(build(args,*key)for key in itertools.product((0,1),(2,3),(0,1),(0,1)))
    assert len(tests)==len({s for s,_,_ in tests})==16
    for z in (0,1):
        assert all(bag(r)==bag(tests[z])for r in tests[z::2])
    return tests


@lru_cache(maxsize=3)
def practice(i):
    return tuple(lesson(i,k,a)for k,a in enumerate(learning(i)[0]))


@lru_cache(maxsize=3)
def audit(i):
    data=practice(i)
    keys={s for a in data for s,_,_ in a}
    assert len(data)==128
    study={k:[block(i,j,k)for j in range(24)]for k in PANELS}
    old={s for m in before.deck(i)for _,s in m["turns"]}
    old.update(u[6]for j in range(24)for u in before.branches(i,j))
    old.update(v[0]for k in earlier.PANELS for j in range(24)for v in earlier.block(i,j,k))
    assert not keys.intersection(old)
    for b in study.values():
        q=[s for t in b for s,_,_ in t]
        assert not set(q).intersection(old|keys)
        assert len(q)==len(set(q))==384
        old.update(q)
    return dict(seed=i,prior=before.proof(i),old=pin(earlier.audit(i)),
                lessons=pin(data),held=pin(study),unique=len(keys),
                words=sum(len(WORD.findall(s))for a in data for s,_,_ in a))


if __name__=="__main__":
    for i in (1,2,3):
        a=audit(i)
        print(i,pin(a),a["unique"],a["words"],flush=True)
