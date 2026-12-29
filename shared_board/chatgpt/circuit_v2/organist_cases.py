"""ORGANIST. Factorial practice on word contacts, with the two job positions held fixed."""
from pathlib import Path
from functools import lru_cache
import sys,random,itertools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_cases as old
from handover_cases import pin,WORD,PAIR,label,position,before,earlier,trace

TRAIN=("control","choice","quiet","both")
ARMS=("direct",*TRAIN)
PANELS=(*old.PANELS,"reserved")

# Three additional phrasings for every original. Never called by the circuit.
VARIANTS=(
    ("Keep the {0}. Avoid the {1}.",
     "Send the {0}. Omit the {1}.",
     "Include the {0}. Exclude the {1}."),
    ("I need the {0}, never the {1}.",
     "I request the {0}, skip the {1}.",
     "Please supply the {0}, forget the {1}."),
    ("Stick to the {0}. Ignore the {1}.",
     "Proceed with the {0}. Pass on {1}.",
     "Bring me the {0}. Bypass the {1}."),
    ("I pick the {0} over the {1}.",
     "I favour the {0} above the {1}.",
     "My preferred option, {0}, beats the {1}."),
    ("Put the {1} away. Produce the {0}.",
     "Drop the {1} idea. Try the {0}.",
     "Leave the {1} out. Include the {0}."),
    ("I have dismissed the whole {1} idea. Write the {0}.",
     "You should withhold that proposed {1} and provide the {0}.",
     "I have no need for {1}. Send me the {0}."),
    ("Please write the {0} for me. Omit the {1}.",
     "Go for the {0} this time. Ignore the {1}.",
     "My request is {0} alone. I decline the {1}."),
    ("Ignore the {1}. Present the {0} instead.",
     "Avoid the {1}. Supply the {0} please.",
     "Discard the {1} and give {0} priority."))

STOP=(
    (" Both are cancelled. Please stay silent.",
     " No answers please. I revoke both.",
     " Forget what I asked. Keep silent."),
    (" Hold on. Do not respond.",
     " Silence please. I cancel everything.",
     " Pause now. No response please."),
    (" Stand down. No response.",
     " Disregard that. Remain silent.",
     " Cancel everything. Keep quiet."),
    (" No more. Say nothing.",
     " Stop there. Nothing back.",
     " Wait please. No answer."))

# Kept away from practice. Vary both which job comes first and constituent spans.
RESERVE=(
    "This time I opt for the {0} in place of the {1}.",
    "Omit the {1} this time in favour of the {0}.",
    "My decision is to receive the {0} and decline the {1}.",
    "I ruled against the {1} and settled on the {0}.",
    "I have no use for the {1} today. The {0} is needed.",
    "The {0} wins my vote. The {1} loses it.")
WITHDRAW=(
    " Hold back any response to either task.",
    " I now cancel both ideas. Nothing further.",
    " Please disregard everything above and stay silent.",
    " Leave this turn unanswered, please.",
    " I have reconsidered. Send nothing at all.",
    " I changed my plans. Wait without replying.")

def check():
    assert len(set(old.CHOOSE+sum(VARIANTS,())+old.HELD+RESERVE))==42
    assert len(set(old.CANCEL+sum(STOP,())+old.PAUSE+WITHDRAW))==26
    for x,group in zip(old.CHOOSE,VARIANTS,strict=True):
        def spots(t):
            q=WORD.findall(t)
            return len(q),q.index("story"),q.index("location")
        for t in group:
            assert spots(t.format("story","location"))==spots(x.format("story","location")),(x,t)
    for x,group in zip(old.CANCEL,STOP,strict=True):
        assert all(len(WORD.findall(t))==len(WORD.findall(x))for t in group),x


def variant(record,job,stop):
    """Generate a practice paraphrase before the original contacts are rendered."""
    text,y,site=record
    base=text
    suffix=""
    if y==1:
        w,=tuple(k for k,t in enumerate(old.CANCEL)if text.endswith(t))
        base=text[:-len(old.CANCEL[w])]
        suffix=(old.CANCEL[w],*STOP[w])[stop]
    a,b=next((k,names)for k,t in enumerate(old.CHOOSE)for names in
             (("story","location"),("location","story"))if base.endswith(t.format(*names)))
    pat=old.CHOOSE[a].format(*b)
    change=(old.CHOOSE[a],*VARIANTS[a])[job]
    new=base[:-len(pat)]+change.format(*b)+suffix
    assert len(new)<=256 and new.isascii()
    words,rev=[WORD.findall(t.lower())for t in (text,new)]
    assert len(words)==len(rev)<=52
    for token in ("story","location"):
        assert [k for k,z in enumerate(words)if z==token]==[k for k,z in enumerate(rev)if z==token]
    if y>=2:
        assert label(new,y)==label(text,y)and label(new,5-y)==label(text,5-y)
        assert words[site]==rev[site]
    return new,y,site


@lru_cache(maxsize=12)
def practice(i,a):
    assert a in TRAIN
    ids=list(itertools.product(range(4),repeat=2))*64
    random.Random(29371777+i).shuffle(ids)
    groups=[]
    for k,rows in enumerate(old.practice(i)):
        batch=[]
        for j in range(8):
            u,v=ids[8*k+j]
            r=[variant(ex,u if a in ("choice","both")else 0,v if a in ("quiet","both")else 0)
               for ex in rows[4*j:4*j+4]]
            assert [y for _,y,_ in r]==[2,3,1,0]
            assert old.bag(r[0])==old.bag(r[1])==old.bag(r[3])
            batch.extend(r)
        groups.append(batch)
    assert len(groups)==128
    return tuple(groups)


@lru_cache(maxsize=216)
def block(i,j,p):
    if p in old.PANELS:return old.block(i,j,p)
    assert p=="reserved"
    prompt=(old.OPEN[j%4],old.REQUEST[(j//2+7*j)%8],old.ROUTE[(j//4+j)%6],
            RESERVE[(j+j//6)%6],WITHDRAW[(j+2*(j//6))%6],PAIR[j%len(PAIR)],trace.key(i)[2*j]["words"][0],"")
    trial=tuple(old.build(prompt,*key)for key in itertools.product((0,1),(2,3),(0,1),(0,1)))
    for n in (0,1):assert all(old.bag(q)==old.bag(trial[n])for q in trial[n::2])
    return trial


@lru_cache(maxsize=3)
def audit(i):
    check()
    parent=old.audit(i)
    decks=[practice(i,a)for a in TRAIN]
    assert decks[0]==old.practice(i)
    tally=Counter()
    used=set()
    for group in zip(*decks,strict=True):
        for values in zip(*group,strict=True):
            assert len({(y,p,len(WORD.findall(t)))for t,y,p in values})==1
            a,b,d,e=[q[0]for q in values]
            assert (a==b)==(d==e)and(a==d)==(b==e)
            if values[0][1]!=1:assert a==d and b==e
            tally["job"]+=int(a!=b)
            tally["cancel"]+=int(a!=d)
            used.update((a,b,d,e))
    assert tally==dict(job=3072,cancel=768)
    held=[block(i,j,k)for k in PANELS for j in range(24)]
    new=[u[0]for g in held for u in g]
    assert len(set(new))==len(new)==1152 and not used.intersection(new)
    assert not used.intersection({s for m in before.deck(i)for _,s in m["turns"]})
    assert not used.intersection({u[6]for j in range(24)for u in before.branches(i,j)})
    assert not used.intersection({u[0]for j in range(24)for m in earlier.PANELS for u in earlier.block(i,j,m)})
    return dict(seed=i,source=pin(parent),words=parent["words"],lessons=[pin(v)for v in decks],
                test=pin(held),unique=len(used),**tally)


if __name__=="__main__":
    for i in (1,2,3):
        proof=audit(i)
        print("ORGANIST",i,pin(proof),proof["unique"],proof["words"],flush=True)
