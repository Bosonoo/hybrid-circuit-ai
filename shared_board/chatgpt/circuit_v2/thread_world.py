"""Training-only span labels and held synthetic histories for ordered links."""
import itertools
import random
import string
import torch
import release
import recall_test as r
import quill_world as q
from letter_probe import CAPITAL,SMALL,alphabet


ROLES=("dog","cat","sister","brother","friend","teacher")
TRAIN=20440711
TEST=20450719
STUDY=16
EXAM=8
LENGTHS=range(3,8)


def examples(origin,lengths,n,extra=()):
    rng=random.Random(origin)
    skip=set(r.NAMES+q.LONG+q.PRACTICE+q.FIVE+list(extra))
    skip.update("".join(p) for p in itertools.product(CAPITAL,SMALL,SMALL))
    for role in ROLES:
        for length in lengths:
            names=[]
            while len(names)<n:
                word="".join(rng.choice(string.ascii_lowercase) for _ in range(length)).capitalize()
                if word in skip:
                    continue
                names.append(word)
                skip.add(word)
            yield role,length,names


def practice():
    return list(examples(TRAIN,range(3,7),STUDY))


def held():
    prior=[z for _,_,names in practice() for z in names]
    return list(examples(TEST,LENGTHS,EXAM,prior))


def spellings():
    names=[n for n,_,test in alphabet() if test]
    assert len(names)==125
    return names


def course():
    paint=q.catalog()[0]
    rng=random.Random(TRAIN+1)
    for j,(role,size,names) in enumerate(practice()):
        mode=j%2
        later=names[1:]+names[:1]
        scene,draw=q.picture(rng.choice(paint))
        cup,where=q.ball(("right","middle")[(j//2)%2])
        repeat=lambda pair:[pair]*len(names)
        # Zero means no added start contact. The tags are private targets.
        yield role,size,names,[
            (repeat(q.PREFIX),0),
            (q.tell(names,role,mode),2),
            (q.question(names,role,1-mode),1),
            (q.tell(later,role,1-mode,True),2),
            (repeat(scene),0),(repeat(cup),0),
            (q.question(later,role,mode),1),
            (repeat(draw),0),(repeat(where),0),
        ]


def packet(role,size,lessons):
    dw=release.legacy().dw
    address=ROLES.index(role)
    lines=[]
    codes=[]
    closes=[]
    for lesson,kind in lessons:
        heads,targets=zip(*lesson,strict=True)
        rows=["Q: "+a+"\nA: "+b+"\n" for a,b in lesson]
        assert len(set(map(len,rows)))==1
        x=torch.tensor([dw.encode(t).tolist() for t in rows],dtype=torch.long)
        y=torch.full_like(x,-1)
        if kind:
            # Teaching spans include the terminating punctuation.
            y[:,-size-3]=address+len(ROLES)
            closes.extend(x[:,-2].tolist())
            assert all(t[-size-2:-2].isalpha() for t in rows)
        if kind==2:
            mark=len(heads[0])+3-size-2
            assert all(len(h)==len(heads[0]) and h[-size-1:]==out[-size-1:]
                       for h,out in zip(heads,targets,strict=True))
            assert torch.equal(x[:,mark+1:mark+size+2],x[:,-size-2:-1])
            y[:,mark]=address
            closes.extend(x[:,mark+size+1].tolist())
        lines.append(x)
        codes.append(y)
    return torch.cat(lines,1),torch.cat(codes,1),closes
