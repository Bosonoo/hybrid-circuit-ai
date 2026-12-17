"""R3TURN. A responsive teacher can withhold a clue. Only raw RGB and text enter."""
from pathlib import Path
from typing import NamedTuple
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ponder_world import Dialogue,TEXT,Cards,sample,unique,Packet,graph,fingerprint
from rival_exam import SETTINGS,BEFORE,separate

CODE="R3TURN"
SALT=(493717,942061)
N=128
DECKS=("plain","aside","cross")
CUES=("first","left","right","repeat","replace","absent","noise","direct")
TRIALS=("request","left","right","repeat","reply","replace","absent","noise","direct")
# Both styles have 38 new surface forms. Aside adds previously ignored
# words, Cross changes how words from different tasks occur together.
ASIDE={k:tuple(("for today "+f) for f in rows) if k!="show" else rows
       for k,rows in TEXT.items()}
CROSS={
    "show":TEXT["show"],
    "go":("from this {} go to that {}.","this {} leads right to {}.",
          "here go from {} to this {}.","{} points towards this {}."),
    "back":("to this {} go from that {}.","this {} comes after the {}.",
            "here go to {} from this {}.","{} directly follows this {}."),
    "plus":("from this {} also go to that {}.","this {} also leads right to {}.",
            "here also go from {} to this {}.","{} also points towards this {}."),
    "other":("to this {} also go from that {}.","this {} also comes after the {}.",
             "here also go to {} from this {}.","{} also directly follows this {}."),
    "ignore":("do not go from this {} to {}.","imagine this {} leads to {}.",
              "ignore this link from {} to that {}.","skip this path to {} from {}.",
              "suppose this {} follows {}.","never mind this link from {} to {}."),
    "begin":("first take this clue {}.","please begin with this {}.",
             "start here with this {}.","consider this clue {}."),
    "join":("and also this {}.","please combine with this {}.",
            "also take this other clue {}.","now add this clue {}."),
    "change":("instead follow that clue {}.","actually switch to this {}.",
              "please replace this with {}.","forget that and then follow {}."),
    "single":("please follow this clue {}.","find that clue {}.",
              "now trace from this {}.","where is that clue {}?")}


def check():
    for j,items in enumerate((ASIDE,CROSS)):
        for old in (*BEFORE,*SETTINGS,*((ASIDE,) if j else ())):
            assert separate(items,old)==(38,38)
        Dialogue("cpu",True,items)


class Turns(NamedTuple):
    background:Packet
    prompts:Packet
    truth:torch.Tensor
    lengths:torch.Tensor

    def proof(self):
        return fingerprint((*self.background,*self.prompts,*self[2:]))

    def part(self,lo,hi):
        packet=lambda p:Packet(*(x[lo:hi] for x in p))
        return Turns(packet(self.background),packet(self.prompts),self.truth[lo:hi],self.lengths[lo:hi])


def make(seed,style,n=N):
    held=style!="practice"
    form={"practice":TEXT,"plain":TEXT,"aside":ASIDE,"cross":CROSS}[style]
    book=Dialogue("cpu",held,form)
    r=np.random.default_rng(seed+87083)
    ix=np.arange(n)
    names=sample(r,n,16,book.n)
    cards=Cards("cpu",seed+602711,held)
    glyphs=cards.world.motifs[unique(r,len(cards.world.motifs),n)]
    # Three, four and four beats, or four beats on every path.
    lengths=np.where(r.random((n,1))<.5,4,
                     np.array([3,4,4])[r.random((n,3)).argsort(1)])
    raw,marks,access=graph(np.random.default_rng(seed+9011),book,names,lengths)
    a,b,c=r.random((n,3)).argsort(1).T
    source=names[ix,3+a]
    first=book.code(r,"begin",source)
    state=r.bit_generator.state
    join=[]
    for option in (c,b,a):
        r.bit_generator.state=state
        join.append(book.code(r,"join",names[ix,3+option]))
    assert (book.letters[join[0]]!=book.letters[join[1]]).any(-1).sum(-1).eq(1).all()
    alternate=book.code(r,"change",access[ix,a])
    absent=book.code(r,"single",names[:,15])
    noise=book.code(r,"ignore",source,names[:,15])
    direct=book.code(r,"single",access[ix,c])
    sentences=np.stack((first,*join,alternate,absent,noise,direct),1)
    markers=torch.full((n,raw.shape[1]+1),-1,dtype=torch.long)
    markers[:,:3]=torch.from_numpy(marks)
    frames,where=cards.draw(glyphs,markers)
    def packet(lines,views):
        return Packet(book.end[lines],book.letters[lines],views)
    history=packet(raw,frames[:,:-1])
    prompts=packet(sentences,frames[:,-1:].expand(-1,len(CUES),-1,-1,-1))
    dest=np.stack((a,b,c,a,b,a,a,c,c),1)
    coordinates=where[:,-1][ix[:,None],dest]
    spelling=book.spelling[names[ix[:,None],dest]]
    ink=glyphs[ix[:,None],dest]
    truth=torch.cat((coordinates[...,None],spelling,ink),-1)
    # Mechanical targets for readout scoring. No pointer expected on an
    # unresolved question or an unconnected name.
    truth[:,[0,3,6]]=-1
    return Turns(history,prompts,truth,torch.from_numpy(lengths))


if __name__=="__main__":
    check()
    print("New forms and substitutions checked.")
