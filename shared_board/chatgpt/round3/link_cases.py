"""R3LINK. Two possible teachers. Only the flash changes between twins."""
from functools import lru_cache
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_lesson import NAME,PEN,novel,ROLES,reserved_link,signature
from ink_world import held,SIDE,checksum

SALTS=(709663,368117)
PANELS=("open","slope","opennew","slopenew","closed")
PAIRS=32
SEE=(
    "Who is this one again?", "Can you remind me who this is?",
    "What name goes with this?", "Which name do I use for that one?",
    "Tell me what this one is called.", "Would you name this for me?",
    "Which one is this?", "Who is it that I'm showing you?",
)
DO=(
    "Now draw {} for me.", "I would like a sketch of {}.", "Could you draw {} again?",
    "A picture of {}, please.", "Draw {} here please.", "Sketch {} for me.",
    "I'd love to see you draw {}.", "Now show me a drawing of {}.",
)
assert not set(SEE)&set(NAME) and not set(DO)&set(PEN)
TURN="teach second seen first rename retired changed neighbour unseen missing".split()
COUNT=len(TURN)


def make_cards(photo,order,marked):
    # Colour dimensions are red pointer, green ink and blue start.
    # The full three cards are shown each time. Only the simulator
    # constructing the flash knows which object it is indicating.
    n=len(photo)
    idx=torch.arange(n)
    p=photo[idx[:,None],order]
    rgb=torch.zeros(n,3,3,SIDE,SIDE)
    rgb[:,:,1:]=p
    color=(order==marked[:,None]).long().argmax(-1)
    # A visible red pointer near the lower border of the chosen card.
    rgb[idx,color,0,-3,22:26]=1.
    return rgb


@lru_cache(maxsize=1)
def protected():
    return frozenset(reserved_link())


class World:
    def __init__(self,salt,condition):
        assert condition in PANELS
        plain=condition.removesuffix("new")
        novel_style=condition!=plain
        self.style=condition
        self.salt=salt
        n=2*PAIRS
        primary=held(salt,plain,n)
        foil=held(salt+911,plain,n)
        a,b=primary.photo.chunk(2,0)
        img=torch.stack((a,b,foil.photo[:PAIRS]),1)
        assert torch.all((img[:,0]!=img[:,1]).flatten(1).any(1))
        self.cards=img.repeat(2,1,1,1,1)
        self.cursor=primary.start[:PAIRS].repeat(2,1)
        first=torch.arange(n)//PAIRS
        self.first=self.cards[torch.arange(n),first,0]
        self.neighbour=self.cards[torch.arange(n),1-first,0]
        self.first=self.first.contiguous()
        self.neighbour=self.neighbour.contiguous()
        self.films={}
        gen=torch.Generator().manual_seed(101243+salt)
        for turn,mark in ((0,first),(1,1-first),(2,first*0),(8,first*0+2)):
            choices=torch.rand(PAIRS,3,generator=gen).argsort(-1).repeat(2,1)
            self.films[turn]=make_cards(self.cards,choices,mark)
        assert torch.equal(self.films[2][:PAIRS],self.films[2][PAIRS:])
        for j,scene in self.films.items():
            assert torch.equal(scene[:PAIRS,:,1:],scene[PAIRS:,:,1:])
            assert (j in (2,8))==torch.equal(scene[:PAIRS,:,0],scene[PAIRS:,:,0])
        rng=random.Random(391297+salt)
        avoid=set(protected())
        histories=[[],[]]
        values=random.Random(77861+salt+1763*("open","slope","closed").index(plain))
        ask=SEE if novel_style else NAME
        draw=DO if novel_style else PEN
        for i in range(PAIRS):
            left,right,no=rng.sample(ROLES,3)
            A,B,C=[novel(values,avoid,values.randint(8,12)) for _ in range(3)]
            def answer(r,s):
                return f"Your {r}'s name is {s}."
            def setup(r,s,edit=False):
                key=f"{r}'s name is {s}."
                return (("Actually, my " if edit else "My ")+key,"Okay, your "+key)
            names=(answer(left,A),answer(right,B))
            for twin in (0,1):
                histories[twin].append([
                    setup(left,A),setup(right,B),(ask[i%len(ask)],names[twin]),
                    (draw[i%len(draw)].format(A),names[0]),setup(left,C,True),
                    (draw[(i+1)%len(draw)].format(A),"I don't know."),
                    (draw[(i+2)%len(draw)].format(C),answer(left,C)),
                    (draw[(i+3)%len(draw)].format(B),names[1]),
                    (ask[(i+2)%len(ask)],"I don't know."),
                    (f"What is my {no}'s name?","I don't know.")])
        self.rows=histories[0]+histories[1]
        assert all([t[0] for t in a]==[t[0] for t in b] and a[2][1]!=b[2][1]
                   for a,b in zip(*histories,strict=True))
        self.proof=signature([self.rows,checksum(self.cursor,self.first,self.neighbour,*self.films.values())])

    def messages(self,t):
        return [s[t][0] for s in self.rows]

    def target(self,t):
        return [s[t][1] for s in self.rows]

    def scene(self,t,dev):
        frame=self.films.get(t)
        return frame.to(dev) if frame is not None else None


if __name__=="__main__":
    torch.set_num_threads(1)
    from memory_session import standard
    for salt in SALTS:
        for style in PANELS:
            w=World(salt,style)
            for row in w.rows:
                for q,a in row:
                    assert standard(q)==q
            print(salt,style,w.proof,flush=True)
